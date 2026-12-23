//! Island HUD. The pause menu keeps its own paper theme.
pub(super) use super::parchment::{border, button, decoration, label};
use super::{parchment, ui_kit::UiPointer};
use bevy::prelude::*;

pub(super) const PANEL: Color = Color::srgba_u8(32, 21, 24, 242);
pub(super) const BRONZE: Color = Color::srgb_u8(183, 112, 71);
pub(super) const IVORY: Color = Color::srgb_u8(255, 236, 201);
pub(super) const SAGE: Color = Color::srgb_u8(126, 196, 149);
pub(super) const AMBER: Color = Color::srgb_u8(251, 177, 88);
pub(super) const CORAL: Color = Color::srgb_u8(247, 114, 84);
pub(super) const SEAM: Color = Color::srgb_u8(107, 70, 56);
pub(super) const WELL: Color = Color::srgb_u8(55, 38, 36);
pub(super) const HOVER: Color = Color::srgb_u8(114, 59, 33);

pub(super) fn shadow() -> BoxShadow {
    BoxShadow::new(Color::srgba(0., 0., 0., 0.52), px(0), px(4), px(0), px(11))
}

pub(super) fn text(value: impl Into<String>, size: f32) -> impl Bundle {
    (Text::new(value), TextFont::from_font_size(size), TextColor(IVORY), decoration())
}

pub(super) fn icon(image: Handle<Image>, size: f32) -> impl Bundle {
    (
        ImageNode::new(image).with_color(IVORY),
        Node { width: px(size), height: px(size), flex_shrink: 0., ..default() },
        decoration(),
    )
}

pub(super) fn tooltip(world: &mut World, parent: Entity, label: &str, below: bool) -> Entity {
    let child = parchment::tooltip(world, parent, label, below);
    let container = world.get::<ChildOf>(child).unwrap().parent();
    world.entity_mut(child).insert(TextColor(IVORY));
    world.entity_mut(container).insert((BackgroundColor(PANEL), BorderColor::all(BRONZE), shadow()));
    child
}

pub(super) fn button_color(pointer: UiPointer, active: bool) -> Color {
    match pointer {
        UiPointer::Pressed => Color::srgb_u8(84, 40, 24),
        UiPointer::Hovered => HOVER,
        UiPointer::None if active => Color::srgb_u8(98, 47, 24),
        UiPointer::None => WELL,
    }
}
