//! Shared, single-line keyboard entry for artwork labels and creature names.
use bevy::input::keyboard::{KeyCode, KeyboardInput};

pub(super) struct TextEntry<F = ()> {
    pub field: F,
    pub buffer: String,
    cursor: usize,
    pub replace: bool,
}

impl<F> TextEntry<F> {
    pub fn selected(field: F, buffer: String) -> Self {
        Self { field, cursor: buffer.chars().count(), buffer, replace: true }
    }

    pub fn display(&self, width: usize) -> String {
        let mut text = self.buffer.clone();
        if !self.replace {
            text.insert(text.char_indices().nth(self.cursor).map_or(text.len(), |s| s.0), '|');
        }
        let len = text.chars().count();
        if len <= width {
            return text;
        }
        // Keep the caret visible when editing either end of a long name.
        let inner = width.saturating_sub(2);
        let start = self.cursor.saturating_sub(width / 2).min(len.saturating_sub(inner));
        let mut out = String::new();
        if start > 0 {
            out.push('…');
        }
        out.extend(text.chars().skip(start).take(inner));
        if start + inner < len {
            out.push('…');
        }
        out
    }

    pub fn key(&mut self, event: &KeyboardInput, ctrl: bool, limit: usize) {
        self.key_limited(event, ctrl, limit, false);
    }

    pub fn key_bytes(&mut self, event: &KeyboardInput, ctrl: bool, limit: usize) {
        self.key_limited(event, ctrl, limit, true);
    }

    fn key_limited(&mut self, event: &KeyboardInput, ctrl: bool, limit: usize, by_bytes: bool) {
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
                for c in text.chars().filter(|c| !c.is_control()) {
                    if self.replace {
                        self.buffer.clear();
                        self.cursor = 0;
                        self.replace = false;
                    }
                    let over = if by_bytes {
                        self.buffer.len() + c.len_utf8() > limit
                    } else {
                        self.buffer.chars().count() >= limit
                    };
                    if over {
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

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::input::{keyboard::Key, ButtonState};

    fn char_event(text: &str) -> KeyboardInput {
        KeyboardInput {
            key_code: KeyCode::KeyA,
            logical_key: Key::Character(text.into()),
            state: ButtonState::Pressed,
            text: Some(text.into()),
            repeat: false,
            window: bevy::ecs::entity::Entity::PLACEHOLDER,
        }
    }

    #[test]
    fn char_limit_and_byte_limit_match_review_and_rename_rules() {
        // Review labels use char count (48 CJK chars = 144 UTF-8 bytes allowed).
        let mut review_label = TextEntry::selected((), String::new());
        review_label.replace = false;
        let long_cjk: String = "耳".repeat(60);
        review_label.key(&char_event(&long_cjk), false, 48);
        assert_eq!(review_label.buffer.chars().count(), 48);
        assert_eq!(review_label.buffer.len(), 144);

        // Creature rename uses UTF-8 byte count (<= 64 bytes -> 21 three-byte CJK chars = 63 bytes).
        let mut creature_name = TextEntry::selected((), String::new());
        creature_name.replace = false;
        creature_name.key_bytes(&char_event(&long_cjk), false, 64);
        assert!(creature_name.buffer.len() <= 64);
        assert_eq!(creature_name.buffer.chars().count(), 21);
    }
}
